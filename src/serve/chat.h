#pragma once

#include "engine/host/scheduler.h"
#include "seppia/engine.h"
#include "serve/openai.h"
#include "serve/responses.h"
#include "text/chat.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace httplib {
struct Request;
struct Response;
}  // namespace httplib

namespace seppia::serve {

enum class ReasoningLoopPolicy : uint8_t {
    recover,
    abort,
};

enum class LoopRecoveryBridge : uint8_t {
    adaptive,
    none,
};

constexpr std::string_view name_of(ReasoningLoopPolicy policy) noexcept {
    return policy == ReasoningLoopPolicy::recover ? "recover" : "abort";
}

constexpr std::string_view name_of(LoopRecoveryBridge bridge) noexcept {
    return bridge == LoopRecoveryBridge::adaptive ? "adaptive" : "none";
}

inline constexpr int k_min_thinking_loop_ngram_tokens = 8;
inline constexpr int k_max_thinking_loop_ngram_tokens = 128;
inline constexpr int k_default_thinking_loop_ngram_tokens = 32;
inline constexpr int k_default_thinking_max_tokens = 49152;
inline constexpr int k_default_thinking_answer_reserve_tokens = 512;
inline constexpr int k_tool_thinking_answer_reserve_tokens = 1024;

std::optional<ReasoningLoopPolicy> parse_reasoning_loop_policy(std::string_view raw);
std::optional<LoopRecoveryBridge> parse_loop_recovery_bridge(std::string_view raw);
std::optional<int> parse_thinking_loop_guard(std::string_view raw);
int effective_thinking_answer_reserve(int max_new_tokens, int reserve_tokens,
                                      bool has_tools) noexcept;

struct LoopRecoveryCounters {
    std::atomic<uint64_t> attempted{0};
    std::atomic<uint64_t> recovered{0};
    std::atomic<uint64_t> budget_closed{0};
    std::atomic<uint64_t> relapsed{0};
    std::atomic<uint64_t> abandoned{0};
    std::atomic<uint64_t> skipped{0};
};

struct RecoveryContext {
    const text::ChatFormat& fmt;
    ReasoningLoopPolicy policy = ReasoningLoopPolicy::recover;
    LoopRecoveryBridge bridge = LoopRecoveryBridge::adaptive;
    std::span<const int32_t> close_thinking_ids;
    std::optional<int32_t> close_thinking_token;
    std::span<const int32_t> bridge_en_ids;
    std::span<const int32_t> bridge_zh_ids;
    int max_ctx_tokens = 0;
    int max_replay_tokens = 16384;
    LoopRecoveryCounters& counters;
    std::function<void(const std::string&)> on_rebase_reasoning;
    int thinking_loop_ngram_tokens = k_default_thinking_loop_ngram_tokens;
    int thinking_max_tokens = k_default_thinking_max_tokens;
    int effective_answer_reserve = 0;
};

struct ServerOptions {
    int max_queue = 4;
    int max_model_len = 0;
    double request_timeout_s = 0.0;
    std::string model_id;
    std::string append_system_prompt;
    Sampling sampling{};
    std::optional<Sampling> non_thinking_sampling;
    ImageOptions images{};
    double decode_idle_timeout_s = 0.0;
    ReasoningLoopPolicy reasoning_loop_policy = ReasoningLoopPolicy::recover;
    LoopRecoveryBridge loop_recovery_bridge = LoopRecoveryBridge::adaptive;
    int max_loop_recovery_replay_tokens = 16384;
    int thinking_loop_ngram_tokens = k_default_thinking_loop_ngram_tokens;
    int thinking_max_tokens = k_default_thinking_max_tokens;
    int thinking_answer_reserve_tokens = k_default_thinking_answer_reserve_tokens;
};

bool should_skip_system_patch(const httplib::Request& req);

class ChatService {
  public:
    ChatService(Engine& engine, const text::ChatFormat& fmt, ServerOptions options = {});
    ~ChatService();

    ChatService(const ChatService&) = delete;
    ChatService& operator=(const ChatService&) = delete;

    const std::string& model_id() const noexcept { return model_id_; }
    int max_model_len() const noexcept { return max_model_len_; }
    Scheduler& scheduler() noexcept { return scheduler_; }

    Json model_card() const;
    Json health_json() const;
    Json live_stats_json() const;

    void handle_completions(const httplib::Request& req, httplib::Response& res);
    void handle_anthropic_messages(const httplib::Request& req, httplib::Response& res);
    void handle_anthropic_count_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_responses_create(const httplib::Request& req, httplib::Response& res);
    void handle_responses_input_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_responses_get(const httplib::Request& req, httplib::Response& res,
                              std::string_view id);
    void handle_responses_delete(const httplib::Request& req, httplib::Response& res,
                                 std::string_view id);
    void close();

  private:
    RecoveryContext recovery_context(int max_new_tokens, bool has_tools,
                                     std::function<void(const std::string&)> on_rebase = {});
    std::string_view effective_system_patch(const httplib::Request& req) const;
    void complete(const httplib::Request& req, httplib::Response& res, ChatRequest request);
    void complete_anthropic(const httplib::Request& req, httplib::Response& res,
                            ChatRequest request);
    void complete_responses(const httplib::Request& req, httplib::Response& res,
                            ChatRequest request, TranslatedResponses translated);

    Engine& engine_;
    const text::ChatFormat& fmt_;
    const std::string model_id_;
    const std::string append_system_prompt_;
    const int max_model_len_;
    const double request_timeout_s_;
    const double decode_idle_timeout_s_;
    const ReasoningLoopPolicy loop_policy_;
    const LoopRecoveryBridge loop_bridge_;
    const int max_loop_recovery_replay_tokens_;
    const int thinking_loop_ngram_tokens_;
    const int thinking_max_tokens_;
    const int thinking_answer_reserve_tokens_;
    const std::vector<int32_t> close_thinking_ids_;
    const std::optional<int32_t> close_thinking_token_;
    const std::vector<int32_t> bridge_en_ids_;
    const std::vector<int32_t> bridge_zh_ids_;
    const SamplingDefaults sampling_defaults_;
    const ImageOptions image_options_;
    const int64_t created_;
    LoopRecoveryCounters loop_stats_;
    ResponsesStore responses_store_;
    Scheduler scheduler_;
};

}  // namespace seppia::serve
