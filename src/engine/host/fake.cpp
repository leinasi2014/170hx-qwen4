#include "engine/host/fake.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

namespace seppia {
namespace {

constexpr int k_image_tile_px = 40;
constexpr auto k_cancel_poll_slice = std::chrono::milliseconds(5);

LiveStats populate_default_stats(const FakeConfig& cfg) {
    LiveStats st = cfg.initial_stats;
    if (st.model_id.empty()) st.model_id = cfg.model_id;
    if (st.gpu_name.empty()) st.gpu_name = "CPU FakeEngine";
    if (st.gpu_cc == 0) st.gpu_cc = 89;
    if (st.gpu_sms == 0) st.gpu_sms = 128;
    if (st.vram_total_bytes == 0) st.vram_total_bytes = std::size_t{24} << 30;
    if (st.vram_used_bytes == 0) st.vram_used_bytes = std::size_t{12} << 30;
    if (st.ready_s <= 0.0) st.ready_s = 0.05;
    if (st.precision_name.empty()) st.precision_name = "int8+nvfp4+k8v4";
    if (st.dense_summary.empty()) st.dense_summary = "int8";
    if (st.kv_bytes == 0) st.kv_bytes = kv::total_bytes(st.kv_format, cfg.max_ctx_tokens);
    st.max_ctx_tokens = cfg.max_ctx_tokens;
    st.active_slots = 0;
    st.max_batch = cfg.max_batch;
    if (st.prefill_chunk_tokens == 0) st.prefill_chunk_tokens = 2048;
    st.has_vision = cfg.has_vision;
    if (!st.parking.host.has_value()) {
        st.parking.host = tier::Usage{0, 0, std::size_t{16} << 30};
    }
    return st;
}

FinishReason natural_cap_finish(int cap, int room, int requested, int output_len) noexcept {
    if (cap == room && room < requested && room < output_len) {
        return FinishReason::ctx_limit;
    }
    if (cap == requested && requested < output_len) {
        return FinishReason::length;
    }
    return FinishReason::stop;
}

}

FakeEngine::FakeEngine(FakeConfig config)
    : config_(std::move(config)), stats_(populate_default_stats(config_)) {
    if (config_.max_ctx_tokens <= 0) {
        throw std::invalid_argument("FakeEngine max_ctx_tokens must be positive");
    }
    if (config_.max_batch < 1 || config_.max_batch > k_max_batch_limit) {
        throw std::invalid_argument("FakeEngine max_batch out of [1, k_max_batch_limit]");
    }
    if (config_.max_batch > 1) config_.continuous_batch = true;
    if (config_.chunk_tokens <= 0) config_.chunk_tokens = 1;
    stats_.max_batch = config_.max_batch;
    slots_.resize(static_cast<std::size_t>(config_.max_batch));
}

LiveStats FakeEngine::live_stats() const {
    std::lock_guard lock(mu_);
    return stats_;
}

std::vector<FakeEngine::Call> FakeEngine::calls() const {
    std::lock_guard lock(mu_);
    return calls_;
}

int FakeEngine::active_slot_count() const {
    std::lock_guard lock(mu_);
    return active_slots_;
}

int FakeEngine::peak_active_slots() const {
    std::lock_guard lock(mu_);
    return peak_active_slots_;
}

int FakeEngine::release_contract_violations() const {
    std::lock_guard lock(mu_);
    return release_violations_;
}

bool FakeEngine::sleep_cancellable(double delay_s, CancelToken cancel) {
    if (delay_s <= 0.0) return !cancel.is_requested();
    const auto delay = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(delay_s));
    const auto deadline = std::chrono::steady_clock::now() + delay;
    while (std::chrono::steady_clock::now() < deadline) {
        if (cancel.is_requested()) return false;
        const auto remaining = deadline - std::chrono::steady_clock::now();
        const auto step = std::min<std::chrono::steady_clock::duration>(remaining, k_cancel_poll_slice);
        if (step > std::chrono::steady_clock::duration::zero()) {
            std::this_thread::sleep_for(step);
        }
    }
    return !cancel.is_requested();
}

void FakeEngine::sleep_batch_cancellable(double delay_s, std::span<const CancelToken> cancels) {
    if (delay_s <= 0.0) return;
    const auto all_cancelled = [&]() noexcept {
        if (cancels.empty()) return false;
        for (const CancelToken& c : cancels) {
            if (!c.is_requested()) return false;
        }
        return true;
    };
    const auto delay = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(delay_s));
    const auto deadline = std::chrono::steady_clock::now() + delay;
    while (std::chrono::steady_clock::now() < deadline) {
        if (all_cancelled()) return;
        const auto remaining = deadline - std::chrono::steady_clock::now();
        const auto step = std::min<std::chrono::steady_clock::duration>(remaining, k_cancel_poll_slice);
        if (step > std::chrono::steady_clock::duration::zero()) {
            std::this_thread::sleep_for(step);
        }
    }
}

int FakeEngine::image_tile_tokens(const PromptImage& img) noexcept {
    if (img.height_px <= 0 || img.width_px <= 0) return 0;
    const int rows = (img.height_px + k_image_tile_px - 1) / k_image_tile_px;
    const int cols = (img.width_px + k_image_tile_px - 1) / k_image_tile_px;
    return rows * cols;
}

FakeEngine::SlotState* FakeEngine::find_slot_locked(int slot_handle) noexcept {
    if (slot_handle <= 0) return nullptr;
    for (SlotState& s : slots_) {
        if (s.occupied && s.handle == slot_handle) return &s;
    }
    return nullptr;
}

int FakeEngine::active_used_ctx_locked() const noexcept {
    int total = 0;
    for (const SlotState& s : slots_) {
        if (s.occupied) total += s.prompt_tokens + s.yielded;
    }
    if (total > 0) return total;
    return static_cast<int>(last_seq_.size());
}

GenerateStats FakeEngine::generate(
    const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens,
    CancelToken cancel,
    std::atomic<int>* reused_tokens_out) {
    if (max_new_tokens < 0) {
        throw std::invalid_argument("max_new_tokens must be non-negative");
    }
    if (!config_.has_vision && !prompt.images.empty()) {
        throw std::invalid_argument("vision is disabled on this engine");
    }
    const int prompt_tokens = static_cast<int>(prompt.ids.size());
    if (prompt.stable_prefix_tokens < 0 || prompt.stable_prefix_tokens > prompt_tokens) {
        throw std::invalid_argument("stable_prefix_tokens out of range");
    }
    if (prompt_tokens >= config_.max_ctx_tokens) {
        throw std::invalid_argument("prompt exceeds max_ctx_tokens");
    }
    for (const int32_t sid : stop_ids) {
        if (sid < 0) throw std::invalid_argument("stop_ids must be non-negative");
    }

    int image_tokens = 0;
    for (const PromptImage& img : prompt.images) image_tokens += image_tile_tokens(img);

    std::size_t call_idx = 0;
    int reused = 0;
    ReuseMode reuse = ReuseMode::none;
    {
        std::lock_guard lock(mu_);
        call_idx = calls_.size();
        calls_.push_back(Call{
            std::vector<int32_t>(prompt.ids.begin(), prompt.ids.end()),
            max_new_tokens,
            sampling,
            static_cast<int>(prompt.images.size()),
            image_tokens,
            prompt.stable_prefix_tokens,
        });
        if (!last_seq_.empty() && last_seq_.size() < prompt.ids.size() &&
            std::equal(last_seq_.begin(), last_seq_.end(), prompt.ids.begin())) {
            reused = static_cast<int>(last_seq_.size());
            reuse = ReuseMode::extend;
        }
        stats_.active_slots = active_slots_ + 1;
    }

    struct ActiveGuard {
        FakeEngine& self;
        bool armed = true;
        ~ActiveGuard() {
            if (!armed) return;
            std::lock_guard lock(self.mu_);
            self.stats_.active_slots = self.active_slots_;
        }
    } active_guard{*this};

    if (reused_tokens_out != nullptr) {
        reused_tokens_out->store(reused, std::memory_order_release);
    }

    if (config_.on_start) config_.on_start();

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> output;
    if (!sampling.forced.empty()) {
        output.assign(sampling.forced.begin(), sampling.forced.end());
    } else if (config_.responder) {
        output = config_.responder(prompt);
    } else {
        output = config_.default_tokens;
    }

    const int room = std::max(0, config_.max_ctx_tokens - prompt_tokens);
    const int requested = std::max(0, max_new_tokens);
    const int cap = std::min({static_cast<int>(output.size()), requested, room});
    const std::unordered_set<int32_t> stops(stop_ids.begin(), stop_ids.end());

    const auto t_prefill_end = std::chrono::steady_clock::now();
    double ttft_s = 0.0;
    int yielded = 0;
    FinishReason finish = FinishReason::stop;
    bool cancelled = false;
    bool stopped = false;
    std::vector<int32_t> emitted;
    emitted.reserve(static_cast<std::size_t>(cap));

    if (cancel.is_requested()) {
        finish = FinishReason::cancelled;
        cancelled = true;
    } else {
        int i = 0;
        while (i < cap) {
            if (!sleep_cancellable(config_.token_delay_s, cancel)) {
                finish = FinishReason::cancelled;
                cancelled = true;
                break;
            }
            const int end = std::min(cap, i + config_.chunk_tokens);
            int emit_end = end;
            bool hit_stop = false;
            for (int k = i; k < end; ++k) {
                if (stops.contains(output[static_cast<std::size_t>(k)])) {
                    emit_end = k + 1;
                    hit_stop = true;
                    break;
                }
            }
            const int count = emit_end - i;
            if (yielded == 0) {
                ttft_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }
            yielded += count;
            emitted.insert(emitted.end(), output.begin() + i, output.begin() + emit_end);
            {
                std::lock_guard lock(mu_);
                calls_[call_idx].yielded_tokens = yielded;
            }
            const bool more = on_tokens
                                  ? on_tokens(std::span<const int32_t>(output.data() + i,
                                                                       static_cast<std::size_t>(count)))
                                  : true;
            i = emit_end;
            if (cancel.is_requested()) {
                finish = FinishReason::cancelled;
                cancelled = true;
                break;
            }
            if (hit_stop) {
                finish = FinishReason::stop;
                stopped = true;
                break;
            }
            if (!more) {
                if (yielded >= requested) {
                    finish = FinishReason::length;
                } else {
                    finish = FinishReason::stop;
                    stopped = true;
                }
                break;
            }
        }
        if (!cancelled && !stopped && finish == FinishReason::stop && i >= cap) {
            finish = natural_cap_finish(cap, room, requested, static_cast<int>(output.size()));
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    GenerateStats st;
    st.prompt_tokens = prompt_tokens;
    st.reused_tokens = reused;
    st.generated_tokens = yielded;
    st.materialized_tokens = cancelled ? 0 : yielded;
    st.drafter_synced = !cancelled;
    st.prefill_s = std::chrono::duration<double>(t_prefill_end - t0).count();
    st.decode_s = std::chrono::duration<double>(t_end - t_prefill_end).count();
    st.ttft_s = ttft_s > 0.0 ? ttft_s : st.prefill_s;
    st.reuse = reuse;
    st.finish = finish;
    st.max_batch = config_.max_batch;
    st.avg_active_batch = 1.0;

    {
        std::lock_guard lock(mu_);
        calls_[call_idx].finish = finish;
        calls_[call_idx].cancelled = cancelled;
        calls_[call_idx].done = true;

        if (prompt.stable_prefix_tokens > 0 &&
            static_cast<std::size_t>(prompt.stable_prefix_tokens) < prompt.ids.size()) {
            last_seq_.assign(prompt.ids.begin(),
                             prompt.ids.begin() + static_cast<std::ptrdiff_t>(prompt.stable_prefix_tokens));
        } else {
            last_seq_.assign(prompt.ids.begin(), prompt.ids.end());
            last_seq_.insert(last_seq_.end(), emitted.begin(), emitted.end());
        }

        stats_.active_slots = active_slots_;
        stats_.used_ctx_tokens = static_cast<int>(last_seq_.size());
        stats_.last_request = st;
    }
    active_guard.armed = false;
    return st;
}

int FakeEngine::begin_request(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                              std::span<const int32_t> stop_ids, CancelToken cancel,
                              std::atomic<int>* reused_tokens_out) {
    if (!supports_continuous_batch()) {
        throw std::logic_error("FakeEngine continuous batching is disabled");
    }
    if (prompt.ids.empty()) {
        throw std::invalid_argument("FakeEngine begin_request requires non-empty prompt.ids");
    }
    if (max_new_tokens < 0) {
        throw std::invalid_argument("FakeEngine begin_request max_new_tokens must be non-negative");
    }
    if (!config_.has_vision && !prompt.images.empty()) {
        throw std::invalid_argument("vision is disabled on this engine");
    }
    const int prompt_tokens = static_cast<int>(prompt.ids.size());
    if (prompt.stable_prefix_tokens < 0 || prompt.stable_prefix_tokens > prompt_tokens) {
        throw std::invalid_argument("FakeEngine begin_request stable_prefix_tokens out of range");
    }
    if (prompt_tokens >= config_.max_ctx_tokens) {
        throw std::invalid_argument("prompt exceeds max_ctx_tokens");
    }
    for (const int32_t sid : stop_ids) {
        if (sid < 0) {
            throw std::invalid_argument("FakeEngine begin_request stop_ids must be non-negative");
        }
    }

    int image_tokens = 0;
    for (const PromptImage& img : prompt.images) image_tokens += image_tile_tokens(img);

    std::size_t phys_idx = slots_.size();
    int handle = -1;
    int reused = 0;
    ReuseMode reuse = ReuseMode::none;
    {
        std::lock_guard lock(mu_);
        if (active_slots_ >= config_.max_batch) {
            throw std::logic_error("FakeEngine begin_request exceeds max_batch slot occupancy");
        }
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            if (!slots_[i].occupied) {
                phys_idx = i;
                break;
            }
        }
        if (phys_idx >= slots_.size()) {
            throw std::logic_error("FakeEngine begin_request found no free physical slot");
        }
        handle = next_slot_handle_++;
        slots_[phys_idx] = SlotState{};
        slots_[phys_idx].occupied = true;
        slots_[phys_idx].handle = handle;
        slots_[phys_idx].prompt_tokens = prompt_tokens;
        ++active_slots_;
        peak_active_slots_ = std::max(peak_active_slots_, active_slots_);
        stats_.active_slots = active_slots_;

        if (!last_seq_.empty() && last_seq_.size() < prompt.ids.size() &&
            std::equal(last_seq_.begin(), last_seq_.end(), prompt.ids.begin())) {
            reused = static_cast<int>(last_seq_.size());
            reuse = ReuseMode::extend;
        }
    }

    struct RollbackGuard {
        FakeEngine& self;
        std::size_t idx;
        bool armed = true;
        ~RollbackGuard() {
            if (!armed) return;
            std::lock_guard lock(self.mu_);
            self.slots_[idx] = SlotState{};
            --self.active_slots_;
            self.stats_.active_slots = self.active_slots_;
            self.stats_.used_ctx_tokens = self.active_used_ctx_locked();
        }
    } rollback{*this, phys_idx};

    if (reused_tokens_out != nullptr) {
        reused_tokens_out->store(reused, std::memory_order_release);
    }

    if (config_.on_start) config_.on_start();

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> output;
    if (!sampling.forced.empty()) {
        output.assign(sampling.forced.begin(), sampling.forced.end());
    } else if (config_.responder) {
        output = config_.responder(prompt);
    } else {
        output = config_.default_tokens;
    }

    const int room = std::max(0, config_.max_ctx_tokens - prompt_tokens);
    const int requested = std::max(0, max_new_tokens);
    const int cap = std::min({static_cast<int>(output.size()), requested, room});

    {
        std::lock_guard lock(mu_);
        const std::size_t call_idx = calls_.size();
        calls_.push_back(Call{
            std::vector<int32_t>(prompt.ids.begin(), prompt.ids.end()),
            max_new_tokens,
            sampling,
            static_cast<int>(prompt.images.size()),
            image_tokens,
            prompt.stable_prefix_tokens,
        });

        SlotState& slot = slots_[phys_idx];
        slot.call_idx = call_idx;
        slot.prompt_ids.assign(prompt.ids.begin(), prompt.ids.end());
        slot.stable_prefix_tokens = prompt.stable_prefix_tokens;
        slot.output = std::move(output);
        slot.emitted.reserve(static_cast<std::size_t>(cap));
        slot.stops.insert(stop_ids.begin(), stop_ids.end());
        slot.prompt_tokens = prompt_tokens;
        slot.reused_tokens = reused;
        slot.reuse = reuse;
        slot.room = room;
        slot.requested = requested;
        slot.cap = cap;
        slot.cancel = cancel;
        slot.t0 = t0;
        slot.t_prefill_end = t0;
        stats_.used_ctx_tokens = active_used_ctx_locked();
    }

    rollback.armed = false;
    return handle;
}

void FakeEngine::step_requests(std::span<const int> slot_handles,
                               std::vector<EngineSlotStep>& out) {
    if (!supports_continuous_batch()) {
        throw std::logic_error("FakeEngine continuous batching is disabled");
    }
    if (slot_handles.empty()) {
        throw std::invalid_argument("FakeEngine step_requests requires non-empty slot_handles");
    }
    const int batch_size = static_cast<int>(slot_handles.size());
    if (batch_size > config_.max_batch) {
        throw std::invalid_argument("FakeEngine step_requests batch exceeds max_batch");
    }

    std::vector<CancelToken> cancels;
    cancels.reserve(slot_handles.size());
    {
        std::lock_guard lock(mu_);
        if (active_slots_ > config_.max_batch) {
            throw std::logic_error("FakeEngine active slot count exceeds max_batch");
        }
        for (std::size_t i = 0; i < slot_handles.size(); ++i) {
            const int h = slot_handles[i];
            if (h <= 0) {
                throw std::invalid_argument("FakeEngine step_requests invalid slot_handle");
            }
            for (std::size_t j = 0; j < i; ++j) {
                if (slot_handles[j] == h) {
                    throw std::invalid_argument("FakeEngine step_requests duplicate slot_handle");
                }
            }
            const SlotState* slot = find_slot_locked(h);
            if (slot == nullptr) {
                throw std::invalid_argument("FakeEngine step_requests unknown slot_handle");
            }
            if (slot->finished) {
                throw std::logic_error("FakeEngine step_requests called on finished slot_handle");
            }
            cancels.push_back(slot->cancel);
        }
    }

    if (config_.on_step) config_.on_step(slot_handles);
    sleep_batch_cancellable(config_.token_delay_s, cancels);

    out.clear();
    out.reserve(slot_handles.size());
    const auto now = std::chrono::steady_clock::now();

    std::lock_guard lock(mu_);
    for (const int h : slot_handles) {
        SlotState* slot_ptr = find_slot_locked(h);
        if (slot_ptr == nullptr) {
            throw std::logic_error("FakeEngine slot disappeared during step_requests");
        }
        SlotState& slot = *slot_ptr;
        if (!slot.prefill_done) {
            slot.prefill_done = true;
            slot.t_prefill_end = now;
        }
        ++slot.step_count;
        slot.active_batch_sum += batch_size;

        EngineSlotStep step;
        step.slot_handle = h;
        step.prefill_done = true;

        if (slot.cancel.is_requested()) {
            slot.finish = FinishReason::cancelled;
            slot.finished = true;
            calls_[slot.call_idx].cancelled = true;
        } else if (slot.cursor >= slot.cap) {
            slot.finish = natural_cap_finish(slot.cap, slot.room, slot.requested,
                                             static_cast<int>(slot.output.size()));
            slot.finished = true;
        } else {
            const int end = std::min(slot.cap, slot.cursor + config_.chunk_tokens);
            int emit_end = end;
            bool hit_stop = false;
            for (int k = slot.cursor; k < end; ++k) {
                if (slot.stops.contains(slot.output[static_cast<std::size_t>(k)])) {
                    emit_end = k + 1;
                    hit_stop = true;
                    break;
                }
            }
            if (slot.yielded == 0 && emit_end > slot.cursor) {
                slot.ttft_s = std::chrono::duration<double>(now - slot.t0).count();
            }
            step.tokens.assign(slot.output.begin() + slot.cursor, slot.output.begin() + emit_end);
            slot.emitted.insert(slot.emitted.end(), step.tokens.begin(), step.tokens.end());
            slot.yielded += emit_end - slot.cursor;
            slot.cursor = emit_end;
            calls_[slot.call_idx].yielded_tokens = slot.yielded;

            if (slot.cancel.is_requested()) {
                slot.finish = FinishReason::cancelled;
                slot.finished = true;
                calls_[slot.call_idx].cancelled = true;
            } else if (hit_stop) {
                slot.finish = FinishReason::stop;
                slot.finished = true;
            } else if (slot.cursor >= slot.cap) {
                slot.finish = natural_cap_finish(slot.cap, slot.room, slot.requested,
                                                 static_cast<int>(slot.output.size()));
                slot.finished = true;
            }
        }

        step.finished = slot.finished;
        step.stats.prompt_tokens = slot.prompt_tokens;
        step.stats.reused_tokens = slot.reused_tokens;
        step.stats.generated_tokens = slot.yielded;
        step.stats.materialized_tokens = slot.yielded;
        step.stats.drafter_synced = true;
        step.stats.prefill_s = std::chrono::duration<double>(slot.t_prefill_end - slot.t0).count();
        step.stats.decode_s = std::chrono::duration<double>(now - slot.t_prefill_end).count();
        step.stats.ttft_s = slot.ttft_s > 0.0 ? slot.ttft_s : step.stats.prefill_s;
        step.stats.reuse = slot.reuse;
        step.stats.finish = slot.finish;
        step.stats.max_batch = config_.max_batch;
        step.stats.avg_active_batch = static_cast<double>(slot.active_batch_sum) /
                                      static_cast<double>(std::max(1, slot.step_count));
        out.push_back(std::move(step));
    }
    stats_.used_ctx_tokens = active_used_ctx_locked();
}

void FakeEngine::release_request(int slot_handle, bool cancelled) noexcept {
    std::lock_guard lock(mu_);
    SlotState* slot_ptr = find_slot_locked(slot_handle);
    if (slot_ptr == nullptr) {
        ++release_violations_;
        return;
    }
    SlotState& slot = *slot_ptr;
    const auto now = std::chrono::steady_clock::now();
    const bool was_cancelled = cancelled || slot.cancel.is_requested() ||
                               (slot.finished && slot.finish == FinishReason::cancelled);
    FinishReason final_finish = FinishReason::stop;
    if (was_cancelled) {
        final_finish = FinishReason::cancelled;
    } else if (slot.finished) {
        final_finish = slot.finish;
    } else {
        final_finish = FinishReason::stop;
    }

    const auto prefill_end = slot.prefill_done ? slot.t_prefill_end : now;
    GenerateStats st;
    st.prompt_tokens = slot.prompt_tokens;
    st.reused_tokens = slot.reused_tokens;
    st.generated_tokens = slot.yielded;
    st.materialized_tokens = was_cancelled ? 0 : slot.yielded;
    st.drafter_synced = !was_cancelled;
    st.prefill_s = std::chrono::duration<double>(prefill_end - slot.t0).count();
    st.decode_s = std::chrono::duration<double>(now - prefill_end).count();
    st.ttft_s = slot.ttft_s > 0.0 ? slot.ttft_s : st.prefill_s;
    st.reuse = slot.reuse;
    st.finish = final_finish;
    st.max_batch = config_.max_batch;
    st.avg_active_batch = slot.step_count > 0
                              ? static_cast<double>(slot.active_batch_sum) /
                                    static_cast<double>(slot.step_count)
                              : 1.0;

    calls_[slot.call_idx].yielded_tokens = slot.yielded;
    calls_[slot.call_idx].finish = final_finish;
    calls_[slot.call_idx].cancelled = was_cancelled;
    calls_[slot.call_idx].done = true;

    if (slot.stable_prefix_tokens > 0 &&
        static_cast<std::size_t>(slot.stable_prefix_tokens) < slot.prompt_ids.size()) {
        last_seq_.assign(slot.prompt_ids.begin(),
                         slot.prompt_ids.begin() + static_cast<std::ptrdiff_t>(slot.stable_prefix_tokens));
    } else {
        last_seq_ = std::move(slot.prompt_ids);
        last_seq_.insert(last_seq_.end(), slot.emitted.begin(), slot.emitted.end());
    }

    slot = SlotState{};
    --active_slots_;
    stats_.active_slots = active_slots_;
    stats_.used_ctx_tokens = active_used_ctx_locked();
    stats_.last_request = st;
}

}
