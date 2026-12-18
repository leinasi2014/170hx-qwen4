#pragma once

#include "seppia/array.h"
#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/tier.h"
#include "seppia/types.h"
#include "seppia/weights_policy.h"

#include <array>
#include <atomic>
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

namespace seppia {

inline constexpr int k_max_batch_limit = 8;

struct CancelToken {
    const std::atomic<bool>* flag = nullptr;

    bool is_requested() const noexcept {
        return flag != nullptr && flag->load(std::memory_order_relaxed);
    }
};

struct Sampling {
    float temperature = 1.0f;
    float top_p = 1.0f;
    std::optional<int> top_k;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    std::optional<uint64_t> seed;
    std::span<const int32_t> forced;
};

struct PromptImage {
    int token_pos = 0;
    int height_px = 0;
    int width_px = 0;
    std::shared_ptr<const std::vector<uint8_t>> rgb;
};

struct Prompt {
    std::span<const int32_t> ids;
    std::span<const PromptImage> images;
    int stable_prefix_tokens = 0;
};

enum class ReuseMode : uint8_t {
    none,
    extend,
    checkpoint,
    parked,
};

inline constexpr auto k_reuse_names = seppia::to_array<std::pair<std::string_view, ReuseMode>>({
    {"none", ReuseMode::none},
    {"extend", ReuseMode::extend},
    {"checkpoint", ReuseMode::checkpoint},
    {"parked", ReuseMode::parked},
});

constexpr std::string_view name_of(ReuseMode m) noexcept { return lookup_name(k_reuse_names, m); }

enum class FinishReason : uint8_t {
    stop,
    length,
    ctx_limit,
    cancelled,
};

inline constexpr auto k_finish_names = seppia::to_array<std::pair<std::string_view, FinishReason>>({
    {"stop", FinishReason::stop},
    {"length", FinishReason::length},
    {"ctx_limit", FinishReason::ctx_limit},
    {"cancelled", FinishReason::cancelled},
});

constexpr std::string_view name_of(FinishReason r) noexcept { return lookup_name(k_finish_names, r); }

struct GenerateStats {
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int generated_tokens = 0;
    int materialized_tokens = 0;
    bool drafter_synced = true;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double ttft_s = 0.0;
    int spec_rounds = 0;
    int spec_accepted_tokens = 0;
    ReuseMode reuse = ReuseMode::none;
    FinishReason finish = FinishReason::stop;
    int max_batch = 1;
    double avg_active_batch = 1.0;
};

struct LiveStats {
    std::string model_id;
    std::string gpu_name;
    std::string gpu_pci_bus_id;
    int gpu_cc = 0;
    int gpu_sms = 0;
    std::size_t vram_used_bytes = 0;
    std::size_t vram_total_bytes = 0;
    double ready_s = 0.0;
    std::string precision_name;
    std::string dense_summary;
    kv::Format kv_format = kv::Format::int8;
    std::size_t kv_bytes = 0;
    int max_ctx_tokens = 0;
    int used_ctx_tokens = 0;
    int prefill_chunk_tokens = 0;
    draft::Kind drafter = draft::Kind::none;
    std::string drafter_label;
    float drafter_min_confidence = 0.0f;
    edit::Kind edit_kind = edit::Kind::none;
    bool has_vision = false;
    tier::Stats parking{};
    GenerateStats last_request{};
    int active_slots = 0;
    int max_batch = 1;
};

enum class ParallelMode : uint8_t {
    none,
    pp,
    tp,
};

inline constexpr auto k_parallel_names = seppia::to_array<std::pair<std::string_view, ParallelMode>>({
    {"none", ParallelMode::none},
    {"pp", ParallelMode::pp},
    {"tp", ParallelMode::tp},
});

constexpr std::string_view name_of(ParallelMode m) noexcept { return lookup_name(k_parallel_names, m); }

enum class AllReduceMode : uint8_t {
    auto_pick,
    direct,
    bounce,
};

inline constexpr auto k_allreduce_names = seppia::to_array<std::pair<std::string_view, AllReduceMode>>({
    {"auto", AllReduceMode::auto_pick},
    {"direct", AllReduceMode::direct},
    {"bounce", AllReduceMode::bounce},
});

constexpr std::string_view name_of(AllReduceMode m) noexcept { return lookup_name(k_allreduce_names, m); }

struct Options {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> ple_path;
    int device_index = 0;
    std::vector<int> devices;
    ParallelMode parallel = ParallelMode::none;
    AllReduceMode allreduce = AllReduceMode::auto_pick;
    bool use_cuda_graphs = true;
    bool use_pruned_unembed = true;
    gpu::Preset preset = gpu::Preset::auto_pick;
    gpu::Overrides overrides{};
    weights::LayerOverrides weight_overrides{};
    draft::Settings drafter{};
    tier::Settings tier{};
    edit::Settings edit{};
    int max_batch = 1;
    int prefill_slice_tokens = 4096;
};

struct EngineSlotStep {
    int slot_handle = -1;
    std::vector<int32_t> tokens;
    bool prefill_done = false;
    bool finished = false;
    std::optional<std::string> failure;
    GenerateStats stats{};
};

class Engine {
  public:
    virtual ~Engine() = default;

    virtual std::string_view model_id() const noexcept = 0;
    virtual int max_ctx_tokens() const noexcept = 0;
    virtual bool has_vision() const noexcept = 0;
    virtual int vision_tile_px() const noexcept { return 40; }
    virtual int head_device() const noexcept { return -1; }
    virtual LiveStats live_stats() const = 0;

    virtual int max_batch() const noexcept { return 1; }
    virtual bool supports_continuous_batch() const noexcept { return false; }

    virtual int begin_request(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                              std::span<const int32_t> stop_ids, CancelToken cancel = {},
                              std::atomic<int>* reused_tokens_out = nullptr) {
        (void)prompt;
        (void)max_new_tokens;
        (void)sampling;
        (void)stop_ids;
        (void)cancel;
        (void)reused_tokens_out;
        throw std::runtime_error("Engine::begin_request: continuous batching not supported");
    }

    virtual void step_requests(std::span<const int> slot_handles,
                               std::vector<EngineSlotStep>& out) {
        (void)slot_handles;
        (void)out;
        throw std::runtime_error("Engine::step_requests: continuous batching not supported");
    }

    virtual void release_request(int slot_handle, bool cancelled) noexcept {
        (void)slot_handle;
        (void)cancelled;
    }

    virtual GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens,
        CancelToken cancel = {},
        std::atomic<int>* reused_tokens_out = nullptr) = 0;
};

std::unique_ptr<Engine> open_engine(const Options& options);

}
