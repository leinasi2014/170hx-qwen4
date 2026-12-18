#pragma once

#include "seppia/engine.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace seppia {

struct FakeConfig {
    std::string model_id = "inkling-2-mini-fake";
    int max_ctx_tokens = 65536;
    int max_batch = 1;
    bool continuous_batch = false;
    bool has_vision = true;
    double token_delay_s = 0.0;
    int chunk_tokens = 1;
    std::vector<int32_t> default_tokens = {101, 102, 103, 104};
    std::function<std::vector<int32_t>(const Prompt&)> responder;
    std::function<void()> on_start;
    std::function<void(std::span<const int>)> on_step;
    LiveStats initial_stats{};
};

class FakeEngine final : public Engine {
  public:
    struct Call {
        std::vector<int32_t> prompt_ids;
        int max_new_tokens = 0;
        Sampling sampling{};
        int image_count = 0;
        int image_tokens = 0;
        int stable_prefix_tokens = 0;
        int yielded_tokens = 0;
        FinishReason finish = FinishReason::stop;
        bool cancelled = false;
        bool done = false;
    };

    explicit FakeEngine(FakeConfig config = {});

    std::string_view model_id() const noexcept override { return config_.model_id; }
    int max_ctx_tokens() const noexcept override { return config_.max_ctx_tokens; }
    bool has_vision() const noexcept override { return config_.has_vision; }
    int max_batch() const noexcept override { return config_.max_batch; }
    bool supports_continuous_batch() const noexcept override {
        return config_.continuous_batch || config_.max_batch > 1;
    }
    LiveStats live_stats() const override;

    GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens,
        CancelToken cancel = {},
        std::atomic<int>* reused_tokens_out = nullptr) override;

    int begin_request(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                      std::span<const int32_t> stop_ids, CancelToken cancel = {},
                      std::atomic<int>* reused_tokens_out = nullptr) override;
    void step_requests(std::span<const int> slot_handles,
                       std::vector<EngineSlotStep>& out) override;
    void release_request(int slot_handle, bool cancelled) noexcept override;

    std::vector<Call> calls() const;
    int active_slot_count() const;
    int peak_active_slots() const;
    int release_contract_violations() const;

  private:
    struct SlotState {
        bool occupied = false;
        int handle = -1;
        std::size_t call_idx = 0;
        std::vector<int32_t> prompt_ids;
        int stable_prefix_tokens = 0;
        std::vector<int32_t> output;
        std::vector<int32_t> emitted;
        std::unordered_set<int32_t> stops;
        int prompt_tokens = 0;
        int reused_tokens = 0;
        ReuseMode reuse = ReuseMode::none;
        int room = 0;
        int requested = 0;
        int cap = 0;
        int cursor = 0;
        int yielded = 0;
        int step_count = 0;
        int active_batch_sum = 0;
        bool prefill_done = false;
        bool finished = false;
        FinishReason finish = FinishReason::stop;
        CancelToken cancel{};
        std::chrono::steady_clock::time_point t0{};
        std::chrono::steady_clock::time_point t_prefill_end{};
        double ttft_s = 0.0;
    };

    static bool sleep_cancellable(double delay_s, CancelToken cancel);
    static void sleep_batch_cancellable(double delay_s, std::span<const CancelToken> cancels);
    static int image_tile_tokens(const PromptImage& img) noexcept;
    SlotState* find_slot_locked(int slot_handle) noexcept;
    int active_used_ctx_locked() const noexcept;

    FakeConfig config_;
    mutable std::mutex mu_;
    LiveStats stats_;
    std::vector<int32_t> last_seq_;
    std::vector<Call> calls_;
    std::vector<SlotState> slots_;
    int next_slot_handle_ = 1;
    int active_slots_ = 0;
    int peak_active_slots_ = 0;
    int release_violations_ = 0;
};

}
