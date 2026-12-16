#pragma once

#include "seppia/array.h"
#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights_policy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models {

enum class ArchFamily : uint8_t {
    unknown = 0,
    inkling2,
    qwen3,
    qwen4,
    llama,
    gemma,
    deepseek,
};

inline constexpr auto k_arch_family_names = seppia::to_array<std::pair<std::string_view, ArchFamily>>({
    {"unknown", ArchFamily::unknown},
    {"inkling2", ArchFamily::inkling2},
    {"qwen3", ArchFamily::qwen3},
    {"qwen4", ArchFamily::qwen4},
    {"llama", ArchFamily::llama},
    {"gemma", ArchFamily::gemma},
    {"deepseek", ArchFamily::deepseek},
});

constexpr std::string_view name_of(ArchFamily family) noexcept {
    return lookup_name(k_arch_family_names, family);
}

struct DetectedModel {
    ArchFamily family = ArchFamily::unknown;
    std::string arch_name;
    ModelConfig config{};
};

struct DeviceShare {
    int device = 0;
    double fraction = 1.0;
};

struct RuntimeConfig {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> ple_path;
    std::vector<int> devices;
    ParallelMode parallel = ParallelMode::none;
    AllReduceMode allreduce = AllReduceMode::auto_pick;
    bool vision_disabled = false;
    ModelConfig model = ModelConfig::inkling2_mini();
    gpu::Facts facts{};
    gpu::Profile profile{};
    weights::Policy policy{};
    int max_ctx_tokens = 65536;
    int cap_ctx_tokens = 65536;
    bool use_cuda_graphs = true;
    bool use_pruned_unembed = true;
    bool enable_spec = false;
    int max_batch = 1;
    int prefill_slice_tokens = 4096;
    gpu::Preset preset = gpu::Preset::auto_pick;
    bool kv_explicit = false;
};

struct PrefillRequest {
    std::span<const int32_t> tokens;
    std::span<const PromptImage> images;
    int start_pos = 0;
    bool record_taps = false;
    CancelToken cancel{};
};

struct PrefillResult {
    const float* last_logits_dev = nullptr;
    int processed_tokens = 0;
    bool cancelled = false;
};

struct SpecStats {
    int generated_tokens = 0;
    int materialized_tokens = 0;
    int rounds = 0;
    int accepted_tokens = 0;
    bool drafter_synced = true;
    FinishReason finish = FinishReason::stop;
};

struct PrefillSliceStatus {
    int processed_tokens = 0;
    int cursor = 0;
    int total_tokens = 0;
    bool done = false;
    bool cancelled = false;
};

struct SlotStepResult {
    std::array<int32_t, 16> tokens{};
    int token_count = 0;
    int draft_proposed = 0;
    int draft_accepted = 0;
    int rounds = 0;
    int new_pos = 0;
    bool finished = false;
    FinishReason finish = FinishReason::stop;
    bool decode_graph_on = true;
    bool spec_graph_on = true;
    const char* graph_off_reason = nullptr;
    bool drafter_synced = true;

    constexpr std::span<const int32_t> emitted() const noexcept {
        return std::span<const int32_t>(tokens.data(), static_cast<std::size_t>(token_count));
    }
};

constexpr FinishReason finish_reason_of(bool cancelled, bool hit_stop, bool hit_len,
                                        bool stopped_by_cb) noexcept {
    if (cancelled) return FinishReason::cancelled;
    if (hit_stop) return FinishReason::stop;
    if (hit_len) return FinishReason::length;
    if (stopped_by_cb) return FinishReason::stop;
    return FinishReason::ctx_limit;
}

class ModelRuntime {
  public:
    virtual ~ModelRuntime() = default;

    virtual const ModelConfig& config() const noexcept = 0;
    virtual const gpu::Facts& facts() const noexcept = 0;
    virtual const gpu::Paths& paths() const noexcept = 0;
    virtual Stream stream() const noexcept = 0;
    virtual void drain_all() noexcept {}
    virtual const edit::Plan& edit_plan() const noexcept = 0;
    virtual const weights::Policy& resolved_policy() const noexcept = 0;
    virtual uint64_t model_hash() const noexcept = 0;
    virtual std::string_view family_name() const noexcept = 0;
    virtual int vocab_size() const noexcept = 0;
    virtual int max_ctx_tokens() const noexcept = 0;
    virtual kv::Format kv_format() const noexcept = 0;
    virtual bool has_vision() const noexcept = 0;
    virtual int vision_tile_px() const noexcept { return 40; }
    virtual bool has_drafter() const noexcept = 0;
    virtual bool has_native_mtp() const noexcept { return false; }
    virtual bool has_width(int m) const noexcept = 0;
    virtual int head_device() const noexcept { return -1; }
    virtual std::vector<DeviceShare> device_shares() const { return {}; }
    virtual std::span<const int> verify_widths() const noexcept = 0;

    virtual draft::SharedWeights shared_drafter_weights() const noexcept = 0;
    virtual std::unique_ptr<draft::Drafter> make_native_drafter(
        draft::Kind, const draft::Settings&, int) {
        return nullptr;
    }
    virtual void bind_drafter(draft::Drafter* drafter) = 0;
    virtual void finalize_ctx_and_graphs(int fitted_ctx_tokens) = 0;
    virtual void reset_state() = 0;

    virtual void set_inputs(std::span<const int32_t> tokens, int position) = 0;
    virtual const float* run_step(int m) = 0;
    virtual const float* run_step_eager(int m) = 0;
    virtual void run_greedy_step1() = 0;
    virtual const float* decode_logits(int32_t token, int position) = 0;

    virtual PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) = 0;
    virtual SpecStats run_plain_decode(const float* first_logits_dev, int start_pos,
                                       int max_new_tokens, const Sampling& sampling,
                                       std::span<const int32_t> stop_ids,
                                       const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                       CancelToken cancel,
                                       std::span<const int32_t> prompt_ids = {}) = 0;
    virtual SpecStats run_spec_decode(const float* first_logits_dev, int start_pos,
                                      int max_new_tokens, const Sampling& sampling,
                                      std::span<const int32_t> stop_ids, draft::Drafter& drafter,
                                      const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                      CancelToken cancel,
                                      std::span<const int32_t> prompt_ids = {}) = 0;

    virtual std::size_t checkpoint_bytes() const noexcept = 0;
    virtual std::size_t full_rows_bytes(int tokens) const noexcept = 0;
    virtual void save_device_checkpoint() = 0;
    virtual void restore_device_checkpoint() = 0;
    virtual std::vector<ConstDeviceSpan> park_read_spans(int tokens) const = 0;
    virtual std::vector<DeviceSpan> park_write_spans(int tokens) = 0;
    virtual const float* checkpoint_logits_dev() const noexcept = 0;

    virtual void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const = 0;

    virtual bool supports_continuous_batch() const noexcept { return false; }
    virtual int num_slots() const noexcept { return 1; }
    virtual std::size_t multi_slot_overhead_bytes(int slots) const noexcept {
        (void)slots;
        return 0;
    }

    virtual void reset_slot(int slot) {
        require_single_slot(slot, "ModelRuntime::reset_slot: slot out of range");
        reset_state();
    }

    virtual void save_slot_checkpoint(int slot) {
        require_single_slot(slot, "ModelRuntime::save_slot_checkpoint: slot out of range");
        save_device_checkpoint();
    }

    virtual void restore_slot_checkpoint(int slot) {
        require_single_slot(slot, "ModelRuntime::restore_slot_checkpoint: slot out of range");
        restore_device_checkpoint();
    }

    virtual void clone_slot_checkpoint(int src_slot, int dst_slot, int prefix_tokens) {
        (void)prefix_tokens;
        if (src_slot != 0 || dst_slot != 0) {
            throw std::runtime_error(
                "ModelRuntime::clone_slot_checkpoint: multi-slot cloning not supported");
        }
        restore_device_checkpoint();
    }

    virtual void clone_slot_live(int src_slot, int dst_slot, int prefix_tokens) {
        (void)prefix_tokens;
        if (src_slot != 0 || dst_slot != 0) {
            throw std::runtime_error(
                "ModelRuntime::clone_slot_live: multi-slot cloning not supported");
        }
    }

    virtual std::vector<ConstDeviceSpan> slot_checkpoint_read_spans(int slot,
                                                                    int prefix_tokens) const {
        require_single_slot(slot, "ModelRuntime::slot_checkpoint_read_spans: slot out of range");
        return park_read_spans(prefix_tokens);
    }

    virtual std::vector<DeviceSpan> slot_checkpoint_write_spans(int slot, int prefix_tokens) {
        require_single_slot(slot, "ModelRuntime::slot_checkpoint_write_spans: slot out of range");
        return park_write_spans(prefix_tokens);
    }

    virtual void adopt_slot_checkpoint(int slot, int prefix_tokens) {
        require_single_slot(slot, "ModelRuntime::adopt_slot_checkpoint: slot out of range");
        (void)prefix_tokens;
        restore_device_checkpoint();
    }

    virtual const float* slot_checkpoint_logits_dev(int slot) const {
        require_single_slot(slot, "ModelRuntime::slot_checkpoint_logits_dev: slot out of range");
        return checkpoint_logits_dev();
    }

    virtual void begin_slot_prefill(int slot, const PrefillRequest& req,
                                    draft::Drafter* drafter = nullptr) {
        (void)slot;
        (void)req;
        (void)drafter;
        throw std::runtime_error(
            "ModelRuntime::begin_slot_prefill: continuous batching not supported");
    }

    virtual PrefillSliceStatus advance_slot_prefill(int slot, int max_slice_tokens,
                                                    CancelToken cancel = {}) {
        (void)slot;
        (void)max_slice_tokens;
        (void)cancel;
        throw std::runtime_error(
            "ModelRuntime::advance_slot_prefill: continuous batching not supported");
    }

    virtual SlotStepResult begin_slot_decode(int slot, int max_new_tokens,
                                             const Sampling& sampling,
                                             std::span<const int32_t> prompt_ids,
                                             std::span<const int32_t> stop_ids,
                                             draft::Drafter* drafter = nullptr,
                                             CancelToken cancel = {}) {
        (void)slot;
        (void)max_new_tokens;
        (void)sampling;
        (void)prompt_ids;
        (void)stop_ids;
        (void)drafter;
        (void)cancel;
        throw std::runtime_error(
            "ModelRuntime::begin_slot_decode: continuous batching not supported");
    }

    virtual void step_decode_batch(std::span<const int> active_slots,
                                   std::span<SlotStepResult> results) {
        (void)active_slots;
        (void)results;
        throw std::runtime_error(
            "ModelRuntime::step_decode_batch: continuous batching not supported");
    }

    virtual void abort_slot(int slot, draft::Drafter* drafter = nullptr) {
        require_single_slot(slot, "ModelRuntime::abort_slot: slot out of range");
        reset_state();
        if (drafter != nullptr) drafter->reset_slot(0, stream());
    }

  private:
    static void require_single_slot(int slot, const char* msg) {
        if (slot != 0) throw std::runtime_error(msg);
    }
};

}
